# समस्या निवारण मार्गदर्शिका

यह मार्गदर्शिका Machine Learning for Beginners पाठ्यक्रम पर काम करते समय आने वाली आम समस्याओं को हल करने में आपकी मदद करती है। यदि आपको यहाँ समाधान नहीं मिलता है, तो कृपया देखें [Discord चर्चाएँ](https://aka.ms/foundry/discord) या [समस्या दर्ज करें](https://github.com/microsoft/ML-For-Beginners/issues).

## विषय-सूची

- [इंस्टॉलेशन संबंधी समस्याएँ](#installation-issues)
- [Jupyter Notebook संबंधी समस्याएँ](#jupyter-notebook-issues)
- [Python पैकेज संबंधी समस्याएँ](#python-package-issues)
- [R परिवेश संबंधी समस्याएँ](#r-environment-issues)
- [क्विज़ एप्लिकेशन संबंधी समस्याएँ](#quiz-application-issues)
- [डेटा और फ़ाइल पथ संबंधी समस्याएँ](#data-and-file-path-issues)
- [आम त्रुटि संदेश](#common-error-messages)
- [प्रदर्शन संबंधी समस्याएँ](#performance-issues)
- [परिवेश और कॉन्फ़िगरेशन](#environment-and-configuration)

---

## इंस्टॉलेशन संबंधी समस्याएँ

### Python इंस्टॉलेशन

**समस्या**: `python: command not found`

**समाधान**:
1. यहाँ से Python 3.11 या उससे नया संस्करण इंस्टॉल करें [python.org](https://www.python.org/downloads/)
2. इंस्टॉलेशन सत्यापित करें: `python --version` या `python3 --version`
3. macOS पर/Linux पर, आपको इसके बजाय `python3` का उपयोग करना पड़ सकता है `python`

**समस्या**: Python के कई संस्करणों के कारण टकराव

**समाधान**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter इंस्टॉलेशन

**समस्या**: `jupyter: command not found`

**समाधान**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**समस्या**: Jupyter ब्राउज़र में लॉन्च नहीं होता

**समाधान**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R इंस्टॉलेशन

**समस्या**: R पैकेज इंस्टॉल नहीं होते

**समाधान**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**समस्या**: Jupyter में IRkernel उपलब्ध नहीं है

**समाधान**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook संबंधी समस्याएँ

### कर्नेल संबंधी समस्याएँ

**समस्या**: कर्नेल बार-बार बंद हो जाता है या रीस्टार्ट होता है

**समाधान**:
1. कर्नेल रीस्टार्ट करें: `Kernel → Restart`
2. आउटपुट साफ़ करें और रीस्टार्ट करें: `Kernel → Restart & Clear Output`
3. मेमोरी संबंधी समस्याओं की जाँच करें (देखें [प्रदर्शन संबंधी समस्याएँ](#performance-issues))
4. समस्याग्रस्त कोड पहचानने के लिए सेल अलग-अलग चलाकर देखें

**समस्या**: गलत Python कर्नेल चुना गया है

**समाधान**:
1. वर्तमान कर्नेल जाँचें: `Kernel → Change Kernel`
2. सही Python संस्करण चुनें
3. यदि कर्नेल मौजूद नहीं है, तो इसे बनाएँ:
```bash
python -m ipykernel install --user --name=ml-env
```

**समस्या**: कर्नेल शुरू नहीं होता

**समाधान**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook सेल संबंधी समस्याएँ

**समस्या**: सेल चल रहे हैं, लेकिन आउटपुट दिखाई नहीं दे रहा

**समाधान**:
1. जाँचें कि सेल अभी भी चल रहा है या नहीं (देखें `[*]` संकेतक)
2. कर्नेल रीस्टार्ट करें और सभी सेल चलाएँ: `Kernel → Restart & Run All`
3. JavaScript त्रुटियों के लिए ब्राउज़र कंसोल जाँचें (F12)

**समस्या**: सेल नहीं चला सकते — "Run" पर क्लिक करने पर कोई प्रतिक्रिया नहीं

**समाधान**:
1. जाँचें कि Jupyter सर्वर अभी भी टर्मिनल में चल रहा है या नहीं
2. ब्राउज़र पृष्ठ रीफ़्रेश करें
3. Notebook बंद करके फिर से खोलें
4. Jupyter सर्वर रीस्टार्ट करें

---

## Python पैकेज संबंधी समस्याएँ

### इम्पोर्ट संबंधी त्रुटियाँ

**समस्या**: `ModuleNotFoundError: No module named 'sklearn'`

**समाधान**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**समस्या**: `ImportError: cannot import name 'X' from 'sklearn'`

**समाधान**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### संस्करणों के टकराव

**समस्या**: पैकेज संस्करणों की असंगति संबंधी त्रुटियाँ

**समाधान**:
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

**समस्या**: `pip install` अनुमति संबंधी त्रुटियों के साथ विफल होता है

**समाधान**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### डेटा लोड करने संबंधी समस्याएँ

**समस्या**: `FileNotFoundError` CSV फ़ाइलें लोड करते समय

**समाधान**:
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

## R परिवेश संबंधी समस्याएँ

### पैकेज इंस्टॉलेशन

**समस्या**: कंपाइलेशन संबंधी त्रुटियों के कारण पैकेज इंस्टॉलेशन विफल होता है

**समाधान**:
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

**समस्या**: `tidyverse` इंस्टॉल नहीं होता

**समाधान**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown संबंधी समस्याएँ

**समस्या**: RMarkdown रेंडर नहीं होता

**समाधान**:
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

## क्विज़ एप्लिकेशन संबंधी समस्याएँ

### बिल्ड और इंस्टॉलेशन

**समस्या**: `npm install` विफल होता है

**समाधान**:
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

**समस्या**: पोर्ट 8080 पहले से उपयोग में है

**समाधान**:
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

### बिल्ड संबंधी त्रुटियाँ

**समस्या**: `npm run build` विफल होता है

**समाधान**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**समस्या**: लिंटिंग त्रुटियों के कारण बिल्ड रुक रहा है

**समाधान**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## डेटा और फ़ाइल पथ संबंधी समस्याएँ

### पथ संबंधी समस्याएँ

**समस्या**: Notebook चलाते समय डेटा फ़ाइलें नहीं मिलतीं

**समाधान**:
1. **Notebook हमेशा उस निर्देशिका से चलाएँ जिसमें वे मौजूद हैं**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **कोड में सापेक्ष पथ जाँचें**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **ज़रूरत पड़ने पर पूर्ण पथों का उपयोग करें**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### डेटा फ़ाइलें मौजूद नहीं हैं

**समस्या**: डेटासेट फ़ाइलें मौजूद नहीं हैं

**समाधान**:
1. जाँचें कि डेटा रिपॉज़िटरी में होना चाहिए या नहीं — अधिकांश डेटासेट शामिल होते हैं
2. कुछ पाठों के लिए डेटा डाउनलोड करना पड़ सकता है — पाठ की README देखें
3. सुनिश्चित करें कि आपने नवीनतम बदलाव प्राप्त किए हैं:
   ```bash
   git pull origin main
   ```

---

## आम त्रुटि संदेश

### मेमोरी संबंधी त्रुटियाँ

**त्रुटि**: `MemoryError` या डेटा संसाधित करते समय कर्नेल बंद हो जाता है

**समाधान**:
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

### कन्वर्जेन्स चेतावनियाँ

**चेतावनी**: `ConvergenceWarning: Maximum number of iterations reached`

**समाधान**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### प्लॉटिंग संबंधी समस्याएँ

**समस्या**: Jupyter में प्लॉट दिखाई नहीं देते

**समाधान**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**समस्या**: Seaborn प्लॉट अलग दिखते हैं या त्रुटियाँ देते हैं

**समाधान**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### यूनिकोड/एन्कोडिंग संबंधी त्रुटियाँ

**समस्या**: `UnicodeDecodeError` फ़ाइलें पढ़ते समय

**समाधान**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## प्रदर्शन संबंधी समस्याएँ

### Notebook का धीमा निष्पादन

**समस्या**: Notebook चलने में बहुत धीमे हैं

**समाधान**:
1. **मेमोरी खाली करने के लिए कर्नेल रीस्टार्ट करें**: `Kernel → Restart`
2. **इस्तेमाल नहीं हो रहे Notebook बंद करें** संसाधन खाली करने के लिए
3. **परीक्षण के लिए छोटे डेटा नमूनों का उपयोग करें**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **अपने कोड की प्रोफ़ाइल बनाएँ** अड़चनें खोजने के लिए:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### मेमोरी का अधिक उपयोग

**समस्या**: सिस्टम की मेमोरी खत्म हो रही है

**समाधान**:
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

## परिवेश और कॉन्फ़िगरेशन

### वर्चुअल परिवेश संबंधी समस्याएँ

**समस्या**: वर्चुअल परिवेश सक्रिय नहीं हो रहा

**समाधान**:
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

**समस्या**: पैकेज इंस्टॉल हैं, लेकिन Notebook में नहीं मिलते

**समाधान**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git संबंधी समस्याएँ

**समस्या**: नवीनतम बदलाव प्राप्त नहीं कर सकते — मर्ज टकराव

**समाधान**:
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

### VS Code एकीकरण

**समस्या**: VS Code में Jupyter Notebook नहीं खुलते

**समाधान**:
1. VS Code में Python एक्सटेंशन इंस्टॉल करें
2. VS Code में Jupyter एक्सटेंशन इंस्टॉल करें
3. सही Python इंटरप्रेटर चुनें: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code रीस्टार्ट करें

---

## अतिरिक्त संसाधन

- **Discord चर्चाएँ**: [इसमें प्रश्न पूछें और समाधान साझा करें #ml-for-beginners चैनल](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [शुरुआती लोगों के लिए ML मॉड्यूल](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **वीडियो ट्यूटोरियल**: [YouTube प्लेलिस्ट](https://aka.ms/ml-beginners-videos)
- **समस्या ट्रैकर**: [बग की रिपोर्ट करें](https://github.com/microsoft/ML-For-Beginners/issues)

---

## अब भी समस्याएँ आ रही हैं?

यदि आपने ऊपर दिए गए समाधान आज़माए हैं और फिर भी समस्याएँ आ रही हैं:

1. **मौजूदा समस्याएँ खोजें**: [GitHub समस्याएँ](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord में चर्चाएँ देखें**: [Discord चर्चाएँ](https://aka.ms/foundry/discord)
3. **नई समस्या दर्ज करें**: यह जानकारी शामिल करें:
   - आपका ऑपरेटिंग सिस्टम और संस्करण
   - Python/R संस्करण
   - त्रुटि संदेश (पूरा ट्रेसबैक)
   - समस्या को दोबारा उत्पन्न करने के चरण
   - आपने अब तक क्या-क्या आज़माया है

हम आपकी मदद के लिए यहाँ हैं! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->