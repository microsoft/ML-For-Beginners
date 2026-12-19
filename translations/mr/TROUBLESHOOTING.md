# समस्यानिवारण मार्गदर्शक

Machine Learning for Beginners अभ्यासक्रम वापरताना उद्भवणाऱ्या सामान्य समस्या सोडवण्यासाठी हे मार्गदर्शक मदत करते. येथे उपाय सापडला नाही, तर कृपया [Discord चर्चासत्रे](https://aka.ms/foundry/discord) किंवा [समस्या नोंदवा](https://github.com/microsoft/ML-For-Beginners/issues).

## अनुक्रमणिका

- [स्थापनेतील समस्या](#installation-issues)
- [Jupyter Notebook समस्या](#jupyter-notebook-issues)
- [Python पॅकेज समस्या](#python-package-issues)
- [R वातावरणातील समस्या](#r-environment-issues)
- [क्विझ अनुप्रयोगातील समस्या](#quiz-application-issues)
- [डेटा आणि फाइल पाथच्या समस्या](#data-and-file-path-issues)
- [सामान्य त्रुटी संदेश](#common-error-messages)
- [कार्यक्षमतेच्या समस्या](#performance-issues)
- [वातावरण आणि कॉन्फिगरेशन](#environment-and-configuration)

---

## स्थापनेतील समस्या

### Python स्थापना

**समस्या**: `python: command not found`

**उपाय**:
1. येथून Python 3.11 किंवा त्याहून पुढील आवृत्ती स्थापित करा: [python.org](https://www.python.org/downloads/)
2. स्थापना पडताळा: `python --version` किंवा `python3 --version`
3. macOS वर/Linux वर `python3` याऐवजी वापरावे लागू शकते `python`

**समस्या**: Python च्या अनेक आवृत्त्यांमुळे परस्परविरोध निर्माण होतो

**उपाय**:
```bash
# Use virtual environments to isolate projects
python -m venv ml-env

# Activate virtual environment
# On Windows:
ml-env\Scripts\activate
# On macOS/Linux:
source ml-env/bin/activate
```

### Jupyter स्थापना

**समस्या**: `jupyter: command not found`

**उपाय**:
```bash
# From the repository root, install the course packages
python -m pip install -r requirements.txt

# Or with Python 3 explicitly
python3 -m pip install -r requirements.txt

# Verify installation
jupyter --version
```

**समस्या**: Jupyter ब्राउझरमध्ये सुरू होत नाही

**उपाय**:
```bash
# Try specifying the browser
jupyter notebook --browser=chrome

# Or copy the URL with token from terminal and paste in browser manually
# Look for: http://localhost:8888/?token=...
```

### R स्थापना

**समस्या**: R पॅकेजेस स्थापित होत नाहीत

**उपाय**:
```r
# From the repository root, install the packages used by the R lessons
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])

# If compilation fails, try installing binary versions
install.packages("package-name", type = "binary")
```

**समस्या**: Jupyter मध्ये IRkernel उपलब्ध नाही

**उपाय**:
```r
# In R console
install.packages('IRkernel')
IRkernel::installspec(user = TRUE)
```

---

## Jupyter Notebook समस्या

### कर्नलच्या समस्या

**समस्या**: कर्नल वारंवार बंद पडतो किंवा पुन्हा सुरू होतो

**उपाय**:
1. कर्नल पुन्हा सुरू करा: `Kernel → Restart`
2. आउटपुट साफ करून पुन्हा सुरू करा: `Kernel → Restart & Clear Output`
3. मेमरीच्या समस्यांची तपासणी करा (पहा [कार्यक्षमतेच्या समस्या](#performance-issues))
4. समस्याप्रधान कोड शोधण्यासाठी सेल एकेक करून चालवून पाहा

**समस्या**: चुकीचा Python कर्नल निवडला आहे

**उपाय**:
1. सध्याचा कर्नल तपासा: `Kernel → Change Kernel`
2. योग्य Python आवृत्ती निवडा
3. कर्नल दिसत नसल्यास, तो तयार करा:
```bash
python -m ipykernel install --user --name=ml-env
```

**समस्या**: कर्नल सुरू होत नाही

**उपाय**:
```bash
# Reinstall ipykernel
python -m pip uninstall ipykernel
python -m pip install ipykernel

# Register the kernel again
python -m ipykernel install --user
```

### Notebook सेलच्या समस्या

**समस्या**: सेल चालू आहेत, पण आउटपुट दिसत नाही

**उपाय**:
1. सेल अजूनही चालू आहे का ते तपासा (याकडे लक्ष द्या: `[*]` सूचक)
2. कर्नल पुन्हा सुरू करून सर्व सेल चालवा: `Kernel → Restart & Run All`
3. JavaScript त्रुटींसाठी ब्राउझर कन्सोल तपासा (F12)

**समस्या**: सेल चालवता येत नाहीत — "Run" वर क्लिक केल्यावर प्रतिसाद मिळत नाही

**उपाय**:
1. टर्मिनलमध्ये Jupyter सर्व्हर अजूनही चालू आहे का ते तपासा
2. ब्राउझर पेज रिफ्रेश करा
3. Notebook बंद करून पुन्हा उघडा
4. Jupyter सर्व्हर पुन्हा सुरू करा

---

## Python पॅकेज समस्या

### Import त्रुटी

**समस्या**: `ModuleNotFoundError: No module named 'sklearn'`

**उपाय**:
```bash
python -m pip install scikit-learn

# If you only need the core packages in a separate environment
python -m pip install scikit-learn pandas numpy matplotlib seaborn
```

**समस्या**: `ImportError: cannot import name 'X' from 'sklearn'`

**उपाय**:
```bash
# Update scikit-learn to latest version
python -m pip install --upgrade scikit-learn

# Check version
python -c "import sklearn; print(sklearn.__version__)"
```

### आवृत्त्यांमधील संघर्ष

**समस्या**: पॅकेजच्या आवृत्त्यांतील विसंगतीच्या त्रुटी

**उपाय**:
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

**समस्या**: `pip install` परवानगीच्या त्रुटींमुळे अपयशी ठरते

**उपाय**:
```bash
# Use a virtual environment (recommended)
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS or Linux:
source venv/bin/activate
python -m pip install package-name
```

### डेटा लोड करण्याच्या समस्या

**समस्या**: `FileNotFoundError` CSV फाइल्स लोड करताना

**उपाय**:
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

## R वातावरणातील समस्या

### पॅकेज स्थापना

**समस्या**: कम्पाइल करताना येणाऱ्या त्रुटींमुळे पॅकेजची स्थापना अयशस्वी होते

**उपाय**:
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

**समस्या**: `tidyverse` स्थापित होत नाही

**उपाय**:
```r
# From the repository root, install the maintained course package list
install.packages("pak")
packages <- trimws(readLines("r-packages.txt"))
pak::pkg_install(packages[nzchar(packages) & !startsWith(packages, "#")])
```

### RMarkdown समस्या

**समस्या**: RMarkdown रेंडर होत नाही

**उपाय**:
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

## क्विझ अनुप्रयोगातील समस्या

### बिल्ड आणि स्थापना

**समस्या**: `npm install` अयशस्वी होते

**उपाय**:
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

**समस्या**: 8080 पोर्ट आधीपासून वापरात आहे

**उपाय**:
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

### बिल्डमधील त्रुटी

**समस्या**: `npm run build` अयशस्वी होते

**उपाय**:
```bash
# Check Node.js version (should be 14+)
node --version

# Update Node.js if needed
# Then clean install
rm -rf node_modules package-lock.json
npm install
npm run build
```

**समस्या**: लिंटिंग त्रुटींमुळे बिल्ड होण्यास अडथळा येतो

**उपाय**:
```bash
# Fix auto-fixable issues
npm run lint -- --fix

# Or temporarily disable linting in build
# (not recommended for production)
```

---

## डेटा आणि फाइल पाथच्या समस्या

### पाथच्या समस्या

**समस्या**: Notebook चालवताना डेटा फाइल्स सापडत नाहीत

**उपाय**:
1. **Notebook नेहमी त्याच्या मूळ फोल्डरमधून चालवा**
   ```bash
   cd /path/to/lesson/folder
   jupyter notebook
   ```

2. **कोडमधील सापेक्ष पाथ तपासा**
   ```python
   # Correct path from notebook location
   df = pd.read_csv('../data/filename.csv')
   
   # Not from your terminal location
   ```

3. **गरज पडल्यास निरपेक्ष पाथ वापरा**
   ```python
   import os
   base_path = os.path.dirname(os.path.abspath(__file__))
   data_path = os.path.join(base_path, 'data', 'filename.csv')
   ```

### डेटा फाइल्स उपलब्ध नाहीत

**समस्या**: डेटासेट फाइल्स उपलब्ध नाहीत

**उपाय**:
1. डेटा रिपॉझिटरीमध्ये असायला हवा का ते तपासा — बहुतेक डेटासेट समाविष्ट केलेले आहेत
2. काही धड्यांसाठी डेटा डाउनलोड करावा लागू शकतो — धड्याची README तपासा
3. तुम्ही नवीनतम बदल मिळवले आहेत याची खात्री करा:
   ```bash
   git pull origin main
   ```

---

## सामान्य त्रुटी संदेश

### मेमरीच्या त्रुटी

**त्रुटी**: `MemoryError` किंवा डेटा प्रक्रिया करताना कर्नल बंद पडतो

**उपाय**:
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

### कन्व्हर्जन्सच्या सूचना

**सूचना**: `ConvergenceWarning: Maximum number of iterations reached`

**उपाय**:
```python
from sklearn.linear_model import LogisticRegression

# Increase max iterations
model = LogisticRegression(max_iter=1000)

# Or scale your features first
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### प्लॉटिंगच्या समस्या

**समस्या**: Jupyter मध्ये प्लॉट्स दिसत नाहीत

**उपाय**:
```python
# Enable inline plotting
%matplotlib inline

# Import pyplot
import matplotlib.pyplot as plt

# Show plot explicitly
plt.plot(data)
plt.show()
```

**समस्या**: Seaborn प्लॉट्स वेगळे दिसतात किंवा त्रुटी देतात

**उपाय**:
```python
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# From the repository root, reinstall the course's supported package ranges
# python -m pip install -r requirements.txt
```

### युनिकोड/एन्कोडिंगच्या त्रुटी

**समस्या**: `UnicodeDecodeError` फाइल्स वाचताना

**उपाय**:
```python
# Specify encoding explicitly
df = pd.read_csv('file.csv', encoding='utf-8')

# Or try different encoding
df = pd.read_csv('file.csv', encoding='latin-1')

# For errors='ignore' to skip problematic characters
df = pd.read_csv('file.csv', encoding='utf-8', errors='ignore')
```

---

## कार्यक्षमतेच्या समस्या

### Notebook चालण्यास विलंब

**समस्या**: Notebook चालवायला खूप वेळ लागतो

**उपाय**:
1. **मेमरी मोकळी करण्यासाठी कर्नल पुन्हा सुरू करा**: `Kernel → Restart`
2. **वापरात नसलेले Notebook बंद करा** संसाधने मोकळी करण्यासाठी
3. **चाचणीसाठी डेटाचे छोटे नमुने वापरा**:
   ```python
   # Work with subset during development
   df_sample = df.sample(n=1000)
   ```
4. **तुमच्या कोडचे प्रोफाइलिंग करा** अडथळे शोधण्यासाठी:
   ```python
   %time operation()  # Time single operation
   %timeit operation()  # Time with multiple runs
   ```

### मेमरीचा जास्त वापर

**समस्या**: सिस्टमची मेमरी संपत आहे

**उपाय**:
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

## वातावरण आणि कॉन्फिगरेशन

### व्हर्च्युअल वातावरणाच्या समस्या

**समस्या**: व्हर्च्युअल वातावरण सक्रिय होत नाही

**उपाय**:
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

**समस्या**: पॅकेजेस स्थापित आहेत, पण Notebook मध्ये सापडत नाहीत

**उपाय**:
```bash
# Ensure notebook uses the correct kernel
# Install ipykernel in your venv
python -m pip install ipykernel
python -m ipykernel install --user --name=ml-env --display-name="Python (ml-env)"

# In Jupyter: Kernel → Change Kernel → Python (ml-env)
```

### Git समस्या

**समस्या**: नवीनतम बदल मिळवता येत नाहीत — मर्ज संघर्ष

**उपाय**:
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

### VS Code एकत्रीकरण

**समस्या**: Jupyter Notebook VS Code मध्ये उघडत नाहीत

**उपाय**:
1. VS Code मध्ये Python विस्तार स्थापित करा
2. VS Code मध्ये Jupyter विस्तार स्थापित करा
3. योग्य Python इंटरप्रिटर निवडा: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. VS Code पुन्हा सुरू करा

---

## अतिरिक्त संसाधने

- **Discord चर्चासत्रे**: [मध्ये प्रश्न विचारा आणि उपाय सामायिक करा: #ml-for-beginners चॅनल](https://aka.ms/foundry/discord)
- **Microsoft Learn**: [ML for Beginners मॉड्यूल्स](https://learn.microsoft.com/en-us/collections/qrqzamz1nn2wx3?WT.mc_id=academic-77952-bethanycheum)
- **व्हिडिओ ट्युटोरियल्स**: [YouTube प्लेलिस्ट](https://aka.ms/ml-beginners-videos)
- **समस्या ट्रॅकर**: [बग नोंदवा](https://github.com/microsoft/ML-For-Beginners/issues)

---

## अजूनही समस्या येत आहेत?

वरील उपाय करून पाहिल्यानंतरही समस्या येत असल्यास:

1. **आधीपासून नोंदवलेल्या समस्या शोधा**: [GitHub समस्या](https://github.com/microsoft/ML-For-Beginners/issues)
2. **Discord वरील चर्चासत्रे तपासा**: [Discord चर्चासत्रे](https://aka.ms/foundry/discord)
3. **नवीन समस्या नोंदवा**: खालील माहिती समाविष्ट करा:
   - तुमची ऑपरेटिंग सिस्टम आणि आवृत्ती
   - Python/R आवृत्ती
   - त्रुटी संदेश (पूर्ण ट्रेसबॅक)
   - समस्या पुन्हा निर्माण करण्याच्या पायऱ्या
   - तुम्ही आधीच करून पाहिलेले उपाय

आम्ही मदतीसाठी येथे आहोत! 🚀

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->