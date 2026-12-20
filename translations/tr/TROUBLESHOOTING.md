# Sorun Giderme Kılavuzu

Bu kılavuz, Başlangıç Seviyesine Yönelik Makine Öğrenimi müfredatıyla çalışırken karşılaşabileceğiniz yaygın sorunları çözmenize yardımcı olur. Burada bir çözüm bulamazsanız lütfen [Discord Tartışmaları](https://aka.ms/foundry/discord) veya [bir sorun bildirin](https://github.com/microsoft/ML-For-Beginners/issues).

## İçindekiler

- [Kurulum Sorunları](#installation-issues)
- [Jupyter Notebook Sorunları](#jupyter-notebook-issues)
- [Python Paket Sorunları](#python-package-issues)
- [R Ortamı Sorunları](#r-environment-issues)
- [Sınav Uygulaması Sorunları](#quiz-application-issues)
- [Veri ve Dosya Yolu Sorunları](#data-and-file-path-issues)
- [Yaygın Hata Mesajları](#common-error-messages)
- [Performans Sorunları](#performance-issues)
- [Ortam ve Yapılandırma](#environment-and-configuration)

---

## Kurulum Sorunları

### Python Kurulumu

**Sorun**: `python: command not found`

**Çözüm**:
1. Python 3.11 veya üzeri bir sürümü şuradan yükleyin: [python.org](https://www.python.org/downloads/)
2. Kurulumu doğrulayın: `python --version` veya `python3 --version`
3. macOS'te/Linux'ta, şunu kullanmanız gerekebilir: `python3` yerine `python`

**Sorun**: Birden fazla Python sürümü çakışmalara neden oluyor

**Çözüm**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter Kurulumu

**Sorun**: `jupyter: command not found`

**Çözüm**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**Sorun**: Jupyter tarayıcıda açılmıyor

**Çözüm**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R Kurulumu

**Sorun**: R paketleri yüklenmiyor

**Çözüm**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**Sorun**: IRkernel Jupyter'de kullanılamıyor

**Çözüm**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook Sorunları

### Çekirdek Sorunları

**Sorun**: Çekirdek sürekli kapanıyor veya yeniden başlıyor

**Çözüm**:
1. Çekirdeği yeniden başlatın: `Kernel → Restart`
2. Çıktıyı temizleyip yeniden başlatın: `Kernel → Restart & Clear Output`
3. Bellek sorunlarını kontrol edin (bkz. [Performans Sorunları](#performance-issues))
4. Sorunlu kodu belirlemek için hücreleri tek tek çalıştırmayı deneyin

**Sorun**: Yanlış Python çekirdeği seçilmiş

**Çözüm**:
1. Geçerli çekirdeği kontrol edin: `Kernel → Change Kernel`
2. Doğru Python sürümünü seçin
3. Çekirdek listede yoksa oluşturun:
```bash
python -m ipykernel install --user --name=ml-env
```

**Sorun**: Çekirdek başlatılamıyor

**Çözüm**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook Hücresi Sorunları

**Sorun**: Hücreler çalışıyor ancak çıktı görünmüyor

**Çözüm**:
1. Hücrenin hâlâ çalışıp çalışmadığını kontrol edin (şuna bakın: `[*]` göstergesi)
2. Çekirdeği yeniden başlatıp tüm hücreleri çalıştırın: `Kernel → Restart & Run All`
3. JavaScript hataları için tarayıcı konsolunu kontrol edin (F12)

**Sorun**: Hücreler çalıştırılamıyor - "Çalıştır" düğmesine tıklandığında yanıt alınmıyor

**Çözüm**:
1. Jupyter sunucusunun terminalde hâlâ çalışıp çalışmadığını kontrol edin
2. Tarayıcı sayfasını yenileyin
3. Notebook'u kapatıp yeniden açın
4. Jupyter sunucusunu yeniden başlatın

---

## Python Paket Sorunları

### İçe Aktarma Hataları

**Sorun**: `ModuleNotFoundError: No module named 'sklearn'`

**Çözüm**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**Sorun**: `ImportError: cannot import name 'X' from 'sklearn'`

**Çözüm**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### Sürüm Çakışmaları

**Sorun**: Paket sürümü uyumsuzluğu hataları

**Çözüm**:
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

**Sorun**: `pip install` izin hatalarıyla başarısız oluyor

**Çözüm**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### Veri Yükleme Sorunları

**Sorun**: `FileNotFoundError` CSV dosyaları yüklenirken

**Çözüm**:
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

## R Ortamı Sorunları

### Paket Kurulumu

**Sorun**: Paket kurulumu derleme hatalarıyla başarısız oluyor

**Çözüm**:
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

**Sorun**: `tidyverse` yüklenmiyor

**Çözüm**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown Sorunları

**Sorun**: RMarkdown oluşturulamıyor

**Çözüm**:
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

## Sınav Uygulaması Sorunları

### Derleme ve Kurulum

**Sorun**: `npm install` başarısız oluyor

**Çözüm**:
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

**Sorun**: 8080 numaralı bağlantı noktası zaten kullanımda

**Çözüm**:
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

### Derleme Hataları

**Sorun**: `npm run build` başarısız oluyor

**Çözüm**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**Sorun**: Lint hataları derlemeyi engelliyor

**Çözüm**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## Veri ve Dosya Yolu Sorunları

### Yol Sorunları

**Sorun**: Notebook'lar çalıştırılırken veri dosyaları bulunamıyor

**Çözüm**:
1. **Notebook'ları her zaman bulundukları dizinden çalıştırın**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **Kodunuzdaki göreli yolları kontrol edin**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **Gerekirse mutlak yollar kullanın**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### Eksik Veri Dosyaları

**Sorun**: Veri kümesi dosyaları eksik

**Çözüm**:
1. Verilerin depoda bulunup bulunmadığını kontrol edin - veri kümelerinin çoğu dahildir
2. Bazı derslerde verileri indirmeniz gerekebilir - dersin README dosyasını kontrol edin
3. En son değişiklikleri çektiğinizden emin olun:
   ```bash
   git pull origin main
   ```

---

## Yaygın Hata Mesajları

### Bellek Hataları

**Hata**: `MemoryError` veya veriler işlenirken çekirdek kapanıyor

**Çözüm**:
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

### Yakınsama Uyarıları

**Uyarı**: `ConvergenceWarning: Maximum number of iterations reached`

**Çözüm**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Grafik Sorunları

**Sorun**: Jupyter'de grafikler görünmüyor

**Çözüm**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**Sorun**: Seaborn grafikleri farklı görünüyor veya hata veriyor

**Çözüm**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### Unicode/Kodlama Hataları

**Sorun**: `UnicodeDecodeError` dosyalar okunurken

**Çözüm**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## Performans Sorunları

### Notebook'ların Yavaş Çalışması

**Sorun**: Notebook'lar çok yavaş çalışıyor

**Çözüm**:
1. **Belleği boşaltmak için çekirdeği yeniden başlatın**: `Kernel → Restart`
2. **Kullanılmayan notebook'ları kapatın** kaynakları boşaltmak için
3. **Test için daha küçük veri örnekleri kullanın**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **Kodunuzun profilini çıkarın** darboğazları bulmak için:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### Yüksek Bellek Kullanımı

**Sorun**: Sistemin belleği tükeniyor

**Çözüm**:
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

## Ortam ve Yapılandırma

### Sanal Ortam Sorunları

**Sorun**: Sanal ortam etkinleştirilemiyor

**Çözüm**:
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

**Sorun**: Paketler yüklü ancak notebook'ta bulunamıyor

**Çözüm**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git Sorunları

**Sorun**: En son değişiklikler alınamıyor - birleştirme çakışmaları

**Çözüm**:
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

### VS Code Entegrasyonu

**Sorun**: Jupyter notebook'ları VS Code'da açılmıyor

**Çözüm**:
1. VS Code'da Python uzantısını yükleyin
2. VS Code'da Jupyter uzantısını yükleyin
3. Doğru Python yorumlayıcısını seçin: `Ctrl+Shift+P` → "Python: Yorumlayıcı Seç"
4. VS Code'u yeniden başlatın

---

## Ek Kaynaklar

- **Discord Tartışmaları**: [Şu kanalda soru sorun ve çözümleri paylaşın: #ml-for-beginners kanalı](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [Başlangıç Seviyesine Yönelik Makine Öğrenimi modülleri](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **Video Eğitimleri**: [YouTube Oynatma Listesi](https://aka.ms/ml-beginners-videos)
- **Sorun Takip Sistemi**: [Hataları bildirin](https://github.com/microsoft/ML-For-Beginners/issues)

---

## Sorunlar Devam Ediyor mu?

Yukarıdaki çözümleri denediyseniz ancak hâlâ sorun yaşıyorsanız:

1. **Mevcut sorunları arayın**: [GitHub Sorunları](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord'daki tartışmaları kontrol edin**: [Discord Tartışmaları](https://aka.ms/foundry/discord)
3. **Yeni bir sorun bildirin**: Şunları ekleyin:
   - İşletim sisteminiz ve sürümü
   - Python/R sürümü
   - Hata mesajı (tam yığın izi)
   - Sorunu yeniden oluşturma adımları
   - Şimdiye kadar denedikleriniz

Size yardımcı olmak için buradayız! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Feragatname**:
Bu belge, AI çeviri hizmeti [Co-op Translator](https://github.com/Azure/co-op-translator) kullanılarak çevrilmiştir. Doğruluk için çaba sarf etsek de, otomatik çevirilerin hata veya yanlışlık içerebileceğini lütfen unutmayınız. Orijinal belge, kendi dilinde yetkili kaynak olarak kabul edilmelidir. Kritik bilgiler için profesyonel insan çevirisi önerilir. Bu çevirinin kullanımı sonucu ortaya çıkabilecek yanlış anlamalardan veya yanlış yorumlamalardan sorumlu değiliz.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->